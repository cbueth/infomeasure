// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete cross-entropy operations.

use infomeasure::estimators::approaches::discrete::DiscreteCounts;
use infomeasure::estimators::approaches::discrete::discrete_utils::count_frequencies_slice;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::CrossEntropy;
use pyo3::prelude::*;

use crate::common::{
    counts_from_frequencies, normalize_raw_buffers, parse_alpha, parse_raw_buffer,
};

pub(crate) const CAPABILITIES: &[&str] = &[
    "cross_entropy.discrete.mle.global",
    "cross_entropy.discrete.miller_madow.global",
    "cross_entropy.discrete.bayes.global",
];

/// Normalize both label buffers through one shared label table and count their
/// empirical supports. Returns `None` when the supports do not intersect.
fn normalized_supports(
    p_ptr: usize,
    p_n: usize,
    p_dtype: &str,
    q_ptr: usize,
    q_n: usize,
    q_dtype: &str,
) -> PyResult<Option<(DiscreteCounts, DiscreteCounts)>> {
    let p_buffer = parse_raw_buffer(p_ptr, p_n, p_dtype)?;
    let q_buffer = parse_raw_buffer(q_ptr, q_n, q_dtype)?;
    let normalized = normalize_raw_buffers(&[p_buffer, q_buffer])?;
    let p_codes = normalized.items[0].as_slice();
    let q_codes = normalized.items[1].as_slice();

    let p_map = count_frequencies_slice(p_codes);
    let q_map = count_frequencies_slice(q_codes);
    let common_support = p_map.keys().any(|label| q_map.contains_key(label));
    if !common_support {
        return Ok(None);
    }
    let p_support = counts_from_frequencies(p_map, "normalized P")?;
    let q_support = counts_from_frequencies(q_map, "normalized Q")?;
    Ok(Some((p_support, q_support)))
}

/// Global discrete maximum-likelihood cross-entropy from two raw label
/// buffers; returns `(global_nats, common_support)`.
#[pyfunction]
fn discrete_cross_entropy_mle_global(
    p_ptr: usize,
    p_n: usize,
    p_dtype: &str,
    q_ptr: usize,
    q_n: usize,
    q_dtype: &str,
) -> PyResult<(f64, bool)> {
    let Some((p_support, q_support)) =
        normalized_supports(p_ptr, p_n, p_dtype, q_ptr, q_n, q_dtype)?
    else {
        return Ok((0.0, false));
    };
    let p = Entropy::new_discrete_from_counts(&p_support);
    let q = Entropy::new_discrete_from_counts(&q_support);
    Ok((p.cross_entropy(&q), true))
}

/// Global Miller-Madow cross-entropy from two raw label buffers; returns
/// `(global_nats, common_support)`.
#[pyfunction]
fn discrete_cross_entropy_miller_madow_global(
    p_ptr: usize,
    p_n: usize,
    p_dtype: &str,
    q_ptr: usize,
    q_n: usize,
    q_dtype: &str,
) -> PyResult<(f64, bool)> {
    let Some((p_support, q_support)) =
        normalized_supports(p_ptr, p_n, p_dtype, q_ptr, q_n, q_dtype)?
    else {
        return Ok((0.0, false));
    };
    let p = Entropy::new_miller_madow_from_counts(&p_support);
    let q = Entropy::new_miller_madow_from_counts(&q_support);
    Ok((p.cross_entropy(&q), true))
}

/// Global Bayesian cross-entropy from two raw label buffers; returns
/// `(global_nats, common_support)`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn discrete_cross_entropy_bayes_global(
    p_ptr: usize,
    p_n: usize,
    p_dtype: &str,
    q_ptr: usize,
    q_n: usize,
    q_dtype: &str,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<(f64, bool)> {
    let alpha = parse_alpha(alpha_kind, alpha_value)?;
    let Some((p_support, q_support)) =
        normalized_supports(p_ptr, p_n, p_dtype, q_ptr, q_n, q_dtype)?
    else {
        return Ok((0.0, false));
    };
    let p = Entropy::new_bayes_from_counts(&p_support, alpha.clone(), k_override);
    let q = Entropy::new_bayes_from_counts(&q_support, alpha, k_override);
    Ok((p.cross_entropy(&q), true))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_cross_entropy_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete_cross_entropy_miller_madow_global,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        discrete_cross_entropy_bayes_global,
        module
    )?)?;
    Ok(())
}
