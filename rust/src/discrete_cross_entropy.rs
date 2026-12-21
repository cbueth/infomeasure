// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete cross-entropy operations.

use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
use infomeasure::estimators::approaches::discrete::counts::DiscreteCounts;
use infomeasure::estimators::approaches::discrete::discrete_utils::count_frequencies_slice;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::CrossEntropy;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::common::{normalize_raw_buffers, parse_raw_buffer, read_data};

pub(crate) const CAPABILITIES: &[&str] = &[
    "cross_entropy.discrete.mle.global",
    "cross_entropy.discrete.miller_madow",
    "cross_entropy.discrete.bayes",
];

/// Calculate global discrete maximum-likelihood cross-entropy from two raw
/// label buffers and report whether their empirical supports intersect.
///
/// Both buffers are normalized through one shared label table so equal
/// mathematical labels share codes across arrays and integer widths. The core
/// counts constructor builds global-only estimators without retaining raw
/// observations. Returned values are `(global_nats, common_support)`; the
/// Python adapter owns the warning and zero behavior for empty intersection.
#[pyfunction]
fn discrete_cross_entropy_mle_global(
    p_ptr: usize,
    p_n: usize,
    p_dtype: &str,
    q_ptr: usize,
    q_n: usize,
    q_dtype: &str,
) -> PyResult<(f64, bool)> {
    let p_buffer = parse_raw_buffer(p_ptr, p_n, p_dtype)?;
    let q_buffer = parse_raw_buffer(q_ptr, q_n, q_dtype)?;
    let normalized = normalize_raw_buffers(&[p_buffer, q_buffer])?;
    let p_codes = normalized.items[0].as_slice();
    let q_codes = normalized.items[1].as_slice();

    let p_map = count_frequencies_slice(p_codes);
    let q_map = count_frequencies_slice(q_codes);
    let common_support = p_map.keys().any(|label| q_map.contains_key(label));
    if !common_support {
        return Ok((0.0, false));
    }

    let (p_labels, p_counts): (Vec<i32>, Vec<usize>) = p_map.into_iter().unzip();
    let (q_labels, q_counts): (Vec<i32>, Vec<usize>) = q_map.into_iter().unzip();
    let p_support = DiscreteCounts::try_from_vec(p_labels, p_counts).map_err(|error| {
        PyRuntimeError::new_err(format!(
            "Failed to build normalized P support counts: {error}."
        ))
    })?;
    let q_support = DiscreteCounts::try_from_vec(q_labels, q_counts).map_err(|error| {
        PyRuntimeError::new_err(format!(
            "Failed to build normalized Q support counts: {error}."
        ))
    })?;
    let p = Entropy::new_discrete_from_counts(&p_support);
    let q = Entropy::new_discrete_from_counts(&q_support);
    Ok((p.cross_entropy(&q), true))
}

#[pyfunction]
fn discrete_cross_entropy_miller_madow(
    p_ptr: usize,
    p_n: usize,
    q_ptr: usize,
    q_n: usize,
) -> PyResult<f64> {
    let p = Entropy::new_miller_madow(read_data(p_ptr, p_n)?);
    let q = Entropy::new_miller_madow(read_data(q_ptr, q_n)?);
    Ok(p.cross_entropy(&q))
}

#[pyfunction]
fn discrete_cross_entropy_bayes(
    p_ptr: usize,
    p_n: usize,
    q_ptr: usize,
    q_n: usize,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = match alpha_kind {
        "value" => AlphaParam::Value(alpha_value),
        "jeffrey" => AlphaParam::Jeffrey,
        "laplace" => AlphaParam::Laplace,
        "sch-grass" => AlphaParam::SchGrass,
        "min-max" => AlphaParam::MinMax,
        _ => {
            return Err(PyValueError::new_err(format!(
                "Unknown Bayes alpha kind {alpha_kind:?}."
            )));
        }
    };
    let p = Entropy::new_bayes(read_data(p_ptr, p_n)?, alpha.clone(), k_override);
    let q = Entropy::new_bayes(read_data(q_ptr, q_n)?, alpha, k_override);
    Ok(p.cross_entropy(&q))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_cross_entropy_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete_cross_entropy_miller_madow,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(discrete_cross_entropy_bayes, module)?)?;
    Ok(())
}
