// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete cross-entropy operations.

use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::CrossEntropy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::read_data;

pub(crate) const CAPABILITIES: &[&str] = &[
    "cross_entropy.discrete.mle",
    "cross_entropy.discrete.miller_madow",
    "cross_entropy.discrete.bayes",
];

/// Calculate discrete maximum-likelihood cross-entropy.
///
/// Returned values are in natural-log units; the Python adapter applies the
/// requested logarithmic base.
#[pyfunction]
fn discrete_cross_entropy_mle(p_ptr: usize, p_n: usize, q_ptr: usize, q_n: usize) -> PyResult<f64> {
    let p = Entropy::new_discrete(read_data(p_ptr, p_n)?);
    let q = Entropy::new_discrete(read_data(q_ptr, q_n)?);
    Ok(p.cross_entropy(&q))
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
    module.add_function(wrap_pyfunction!(discrete_cross_entropy_mle, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete_cross_entropy_miller_madow,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(discrete_cross_entropy_bayes, module)?)?;
    Ok(())
}
