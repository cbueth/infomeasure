// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete transfer and conditional transfer entropy operations.
//!
//! The core owns the time-delay embedding, history construction and step
//! slicing. The Python adapter only factorises the prepared public inputs and
//! converts the natural-log result into the requested base.

use std::collections::HashMap;

use infomeasure::estimators::approaches::discrete::ansb::AnsbEntropy;
use infomeasure::estimators::approaches::discrete::bayes::{AlphaParam, BayesEntropy};
use infomeasure::estimators::approaches::discrete::{
    DiscreteConditionalTransferEntropy, DiscreteTransferEntropy,
};
use infomeasure::estimators::traits::{GlobalValue, LocalValues};
use infomeasure::estimators::transfer_entropy::TransferEntropy;
use infomeasure::estimators::utils::te_slicing::{cte_slices, te_slices};
use ndarray::ArrayView1;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{read_data, require_buffer};

pub(crate) const CAPABILITIES: &[&str] = &[
    "te.discrete.mle",
    "te.discrete.miller_madow",
    "te.discrete.shrink",
    "te.discrete.grassberger",
    "te.discrete.zhang",
    "te.discrete.chao_shen",
    "te.discrete.bonachela",
    "te.discrete.chao_wang_jost",
    "te.discrete.ansb",
    "te.discrete.bayes",
    "cte.discrete.mle",
    "cte.discrete.miller_madow",
    "cte.discrete.shrink",
    "cte.discrete.grassberger",
    "cte.discrete.zhang",
    "cte.discrete.chao_shen",
    "cte.discrete.bonachela",
    "cte.discrete.chao_wang_jost",
    "cte.discrete.ansb",
    "cte.discrete.bayes",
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

/// Write however many local values the core produced into the caller's buffer.
///
/// The Python caller reserves room for at most one value per input observation;
/// the core decides the actual embedding length.
fn write_local_prefix<E: LocalValues>(
    estimator: &E,
    local_ptr: usize,
    capacity: usize,
) -> PyResult<(usize, f64)> {
    require_buffer(local_ptr, "local")?;
    let output = unsafe { std::slice::from_raw_parts_mut(local_ptr as *mut f64, capacity) };
    let local_values = estimator.local_values();
    let local_slice = local_values
        .as_slice()
        .ok_or_else(|| PyRuntimeError::new_err("The core returned non-contiguous local values."))?;
    if local_slice.len() > capacity {
        return Err(PyRuntimeError::new_err(
            "The core returned more local values than the output buffer can hold.",
        ));
    }
    output[..local_slice.len()].copy_from_slice(local_slice);
    let mean = if local_slice.is_empty() {
        f64::NAN
    } else {
        local_slice.iter().sum::<f64>() / local_slice.len() as f64
    };
    Ok((local_slice.len(), mean))
}

fn alpha_param(alpha_kind: &str, alpha_value: f64) -> PyResult<AlphaParam> {
    match alpha_kind {
        "value" => Ok(AlphaParam::Value(alpha_value)),
        "jeffrey" => Ok(AlphaParam::Jeffrey),
        "laplace" => Ok(AlphaParam::Laplace),
        "sch-grass" => Ok(AlphaParam::SchGrass),
        "min-max" => Ok(AlphaParam::MinMax),
        _ => Err(PyValueError::new_err(format!(
            "Unknown Bayes alpha kind {alpha_kind:?}."
        ))),
    }
}

/// Observation counts of one Python entropy space, used purely to reproduce
/// Python's per-space ANSB/CWJ logger warnings without re-slicing in Python.
struct SpaceStats {
    n: usize,
    k: usize,
    has_singleton_or_doubleton: bool,
}

fn space_stats(columns: &[ArrayView1<'_, i32>]) -> SpaceStats {
    let n = columns.first().map_or(0, |column| column.len());
    if n == 0 {
        return SpaceStats {
            n: 0,
            k: 0,
            has_singleton_or_doubleton: false,
        };
    }
    let mut counts: HashMap<Vec<i32>, usize> = HashMap::new();
    for row in 0..n {
        let key: Vec<i32> = columns.iter().map(|column| column[row]).collect();
        *counts.entry(key).or_insert(0) += 1;
    }
    let has_singleton_or_doubleton = counts.values().any(|&count| count == 1 || count == 2);
    SpaceStats {
        n,
        k: counts.len(),
        has_singleton_or_doubleton,
    }
}

fn te_space_stats(
    source: &ndarray::Array1<i32>,
    destination: &ndarray::Array1<i32>,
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
        space_stats(&marginal_2),
        space_stats(&marginal_1),
        space_stats(&joint),
        space_stats(&dest_columns),
    ]
}

fn cte_space_stats(
    source: &ndarray::Array1<i32>,
    destination: &ndarray::Array1<i32>,
    condition: &ndarray::Array1<i32>,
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
        space_stats(&marginal_2),
        space_stats(&marginal_1),
        space_stats(&joint),
        space_stats(&dest_past_cond),
    ]
}

fn flat_ansb_stats(stats: &[SpaceStats]) -> Vec<usize> {
    stats.iter().flat_map(|space| [space.n, space.k]).collect()
}

macro_rules! te_local {
    ($name:ident, $builder:path, $from_local:expr) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $name(
            source_ptr: usize,
            dest_ptr: usize,
            local_ptr: usize,
            n: usize,
            src_hist_len: i64,
            dest_hist_len: i64,
            step_size: i64,
        ) -> PyResult<(f64, usize)> {
            let (src_hist, dest_hist, step) =
                validate_te_window(n, src_hist_len, dest_hist_len, step_size)?;
            let source = read_data(source_ptr, n)?;
            let destination = read_data(dest_ptr, n)?;
            let estimator = $builder(&source, &destination, src_hist, dest_hist, step);
            let (local_len, local_mean) = write_local_prefix(&estimator, local_ptr, n)?;
            let global = if $from_local {
                local_mean
            } else {
                estimator.global_value()
            };
            Ok((global, local_len))
        }
    };
}

macro_rules! te_global {
    ($name:ident, $builder:path) => {
        #[pyfunction]
        fn $name(
            source_ptr: usize,
            dest_ptr: usize,
            n: usize,
            src_hist_len: i64,
            dest_hist_len: i64,
            step_size: i64,
        ) -> PyResult<f64> {
            let (src_hist, dest_hist, step) =
                validate_te_window(n, src_hist_len, dest_hist_len, step_size)?;
            let source = read_data(source_ptr, n)?;
            let destination = read_data(dest_ptr, n)?;
            let estimator = $builder(&source, &destination, src_hist, dest_hist, step);
            Ok(estimator.global_value())
        }
    };
}

macro_rules! cte_local {
    ($name:ident, $builder:path, $from_local:expr) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $name(
            source_ptr: usize,
            dest_ptr: usize,
            cond_ptr: usize,
            local_ptr: usize,
            n: usize,
            src_hist_len: i64,
            dest_hist_len: i64,
            cond_hist_len: i64,
            step_size: i64,
        ) -> PyResult<(f64, usize)> {
            let (src_hist, dest_hist, cond_hist, step) =
                validate_cte_window(n, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
            let source = read_data(source_ptr, n)?;
            let destination = read_data(dest_ptr, n)?;
            let condition = read_data(cond_ptr, n)?;
            let estimator = $builder(
                &source,
                &destination,
                &condition,
                src_hist,
                dest_hist,
                cond_hist,
                step,
            );
            let (local_len, local_mean) = write_local_prefix(&estimator, local_ptr, n)?;
            let global = if $from_local {
                local_mean
            } else {
                estimator.global_value()
            };
            Ok((global, local_len))
        }
    };
}

macro_rules! cte_global {
    ($name:ident, $builder:path) => {
        #[pyfunction]
        #[allow(clippy::too_many_arguments)]
        fn $name(
            source_ptr: usize,
            dest_ptr: usize,
            cond_ptr: usize,
            n: usize,
            src_hist_len: i64,
            dest_hist_len: i64,
            cond_hist_len: i64,
            step_size: i64,
        ) -> PyResult<f64> {
            let (src_hist, dest_hist, cond_hist, step) =
                validate_cte_window(n, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
            let source = read_data(source_ptr, n)?;
            let destination = read_data(dest_ptr, n)?;
            let condition = read_data(cond_ptr, n)?;
            let estimator = $builder(
                &source,
                &destination,
                &condition,
                src_hist,
                dest_hist,
                cond_hist,
                step,
            );
            Ok(estimator.global_value())
        }
    };
}

te_local!(discrete_te_mle, TransferEntropy::new_discrete_mle, false);
te_local!(
    discrete_te_miller_madow,
    TransferEntropy::new_discrete_miller_madow,
    false
);
te_local!(
    discrete_te_shrink,
    TransferEntropy::new_discrete_shrink,
    true
);
te_local!(
    discrete_te_grassberger,
    TransferEntropy::new_discrete_grassberger,
    true
);
te_local!(discrete_te_zhang, TransferEntropy::new_discrete_zhang, true);

te_global!(
    discrete_te_chao_shen,
    TransferEntropy::new_discrete_chao_shen
);
te_global!(
    discrete_te_bonachela,
    TransferEntropy::new_discrete_bonachela
);

#[pyfunction]
fn discrete_te_chao_wang_jost(
    source_ptr: usize,
    dest_ptr: usize,
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<(f64, Vec<bool>)> {
    let (src_hist, dest_hist, step) =
        validate_te_window(n, src_hist_len, dest_hist_len, step_size)?;
    let source = read_data(source_ptr, n)?;
    let destination = read_data(dest_ptr, n)?;
    let warnings: Vec<bool> = te_space_stats(&source, &destination, src_hist, dest_hist, step)
        .iter()
        .map(|space| !space.has_singleton_or_doubleton)
        .collect();
    let estimator = TransferEntropy::new_discrete_chao_wang_jost(
        &source,
        &destination,
        src_hist,
        dest_hist,
        step,
    );
    Ok((estimator.global_value(), warnings))
}

#[pyfunction]
fn discrete_te_ansb(
    source_ptr: usize,
    dest_ptr: usize,
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
) -> PyResult<(f64, Vec<usize>)> {
    let (src_hist, dest_hist, step) =
        validate_te_window(n, src_hist_len, dest_hist_len, step_size)?;
    let source = read_data(source_ptr, n)?;
    let destination = read_data(dest_ptr, n)?;
    let stats = te_space_stats(&source, &destination, src_hist, dest_hist, step);
    let spans = flat_ansb_stats(&stats);
    if stats.iter().any(|space| space.n <= space.k) {
        // Python returns NaN for any space without coincidences. Skip the core
        // call so its process-wide stderr warning stays suppressed; the Python
        // adapter owns the warning text and no-coincidence handling.
        return Ok((f64::NAN, spans));
    }
    let estimator = DiscreteTransferEntropy::new(
        &source,
        &destination,
        src_hist,
        dest_hist,
        step,
        move |data| AnsbEntropy::new(data, None, f64::INFINITY),
    );
    Ok((estimator.global_value(), spans))
}

#[pyfunction]
fn discrete_te_bayes(
    source_ptr: usize,
    dest_ptr: usize,
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    step_size: i64,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let (src_hist, dest_hist, step) =
        validate_te_window(n, src_hist_len, dest_hist_len, step_size)?;
    let alpha = alpha_param(alpha_kind, alpha_value)?;
    let source = read_data(source_ptr, n)?;
    let destination = read_data(dest_ptr, n)?;
    let estimator = DiscreteTransferEntropy::new(
        &source,
        &destination,
        src_hist,
        dest_hist,
        step,
        move |data| BayesEntropy::new(data, alpha.clone(), k_override),
    );
    Ok(estimator.global_value())
}

cte_local!(
    discrete_cte_mle,
    TransferEntropy::new_cte_discrete_mle,
    false
);
cte_local!(
    discrete_cte_miller_madow,
    TransferEntropy::new_cte_discrete_miller_madow,
    false
);
cte_local!(
    discrete_cte_shrink,
    TransferEntropy::new_cte_discrete_shrink,
    true
);
cte_local!(
    discrete_cte_grassberger,
    TransferEntropy::new_cte_discrete_grassberger,
    true
);
cte_local!(
    discrete_cte_zhang,
    TransferEntropy::new_cte_discrete_zhang,
    true
);

cte_global!(
    discrete_cte_chao_shen,
    TransferEntropy::new_cte_discrete_chao_shen
);
cte_global!(
    discrete_cte_bonachela,
    TransferEntropy::new_cte_discrete_bonachela
);

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_cte_chao_wang_jost(
    source_ptr: usize,
    dest_ptr: usize,
    cond_ptr: usize,
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<(f64, Vec<bool>)> {
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(n, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let source = read_data(source_ptr, n)?;
    let destination = read_data(dest_ptr, n)?;
    let condition = read_data(cond_ptr, n)?;
    let warnings: Vec<bool> = cte_space_stats(
        &source,
        &destination,
        &condition,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    )
    .iter()
    .map(|space| !space.has_singleton_or_doubleton)
    .collect();
    let estimator = TransferEntropy::new_cte_discrete_chao_wang_jost(
        &source,
        &destination,
        &condition,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    );
    Ok((estimator.global_value(), warnings))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_cte_ansb(
    source_ptr: usize,
    dest_ptr: usize,
    cond_ptr: usize,
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
) -> PyResult<(f64, Vec<usize>)> {
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(n, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let source = read_data(source_ptr, n)?;
    let destination = read_data(dest_ptr, n)?;
    let condition = read_data(cond_ptr, n)?;
    let stats = cte_space_stats(
        &source,
        &destination,
        &condition,
        src_hist,
        dest_hist,
        cond_hist,
        step,
    );
    let spans = flat_ansb_stats(&stats);
    if stats.iter().any(|space| space.n <= space.k) {
        return Ok((f64::NAN, spans));
    }
    let estimator = DiscreteConditionalTransferEntropy::new(
        &source,
        &destination,
        &condition,
        src_hist,
        dest_hist,
        cond_hist,
        step,
        move |data| AnsbEntropy::new(data, None, f64::INFINITY),
    );
    Ok((estimator.global_value(), spans))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_cte_bayes(
    source_ptr: usize,
    dest_ptr: usize,
    cond_ptr: usize,
    n: usize,
    src_hist_len: i64,
    dest_hist_len: i64,
    cond_hist_len: i64,
    step_size: i64,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let (src_hist, dest_hist, cond_hist, step) =
        validate_cte_window(n, src_hist_len, dest_hist_len, cond_hist_len, step_size)?;
    let alpha = alpha_param(alpha_kind, alpha_value)?;
    let source = read_data(source_ptr, n)?;
    let destination = read_data(dest_ptr, n)?;
    let condition = read_data(cond_ptr, n)?;
    let estimator = DiscreteConditionalTransferEntropy::new(
        &source,
        &destination,
        &condition,
        src_hist,
        dest_hist,
        cond_hist,
        step,
        move |data| BayesEntropy::new(data, alpha.clone(), k_override),
    );
    Ok(estimator.global_value())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_te_mle, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_miller_madow, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_shrink, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_grassberger, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_zhang, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_chao_shen, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_bonachela, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_chao_wang_jost, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_ansb, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_te_bayes, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_mle, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_miller_madow, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_shrink, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_grassberger, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_zhang, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_chao_shen, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_bonachela, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_chao_wang_jost, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_ansb, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_cte_bayes, module)?)?;
    Ok(())
}
