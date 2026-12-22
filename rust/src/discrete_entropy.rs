// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::Array1;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::{normalize_raw_buffer, read_data, write_locals};

pub(crate) const CAPABILITIES: &[&str] = &[
    "entropy.discrete.mle.global",
    "entropy.discrete.mle.local",
    "entropy.discrete.miller_madow",
    "entropy.discrete.shrink",
    "entropy.discrete.grassberger",
    "entropy.discrete.zhang",
    "entropy.discrete.ansb",
    "entropy.discrete.bonachela",
    "entropy.discrete.chao_shen",
    "entropy.discrete.chao_wang_jost",
    "entropy.discrete.bayes",
];

/// Calculate global discrete maximum-likelihood entropy from one raw label
/// buffer.
///
/// The buffer descriptor is validated and normalized in Rust. The core
/// borrowed-slice global-only constructor avoids an observation copy; dense
/// normalized codes use the known-alphabet fast path.
#[pyfunction]
fn discrete_entropy_mle_global(data_ptr: usize, n: usize, dtype: &str) -> PyResult<f64> {
    let normalized = normalize_raw_buffer(data_ptr, n, dtype)?;
    let codes = normalized.codes.as_slice();
    let estimator = match normalized.alphabet {
        Some(alphabet) => Entropy::new_discrete_from_slice_with_alphabet(codes, alphabet),
        None => Entropy::new_discrete_from_slice(codes),
    };
    Ok(estimator.global_value())
}

/// Calculate local discrete maximum-likelihood entropy into the caller-owned
/// output buffer. Returns ``None`` so the Python protocol derives the global
/// value from the same local values (matching the local-first contract).
#[pyfunction]
fn discrete_entropy_mle_local(
    data_ptr: usize,
    local_ptr: usize,
    n: usize,
    dtype: &str,
) -> PyResult<()> {
    let normalized = normalize_raw_buffer(data_ptr, n, dtype)?;
    let codes = normalized.codes.into_owned();
    let estimator = Entropy::new_discrete(Array1::from_vec(codes));
    write_locals(&estimator, local_ptr, n)?;
    Ok(())
}

#[pyfunction]
fn discrete_entropy_miller_madow(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_miller_madow(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_shrink(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_shrink(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_grassberger(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_grassberger(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_zhang(data_ptr: usize, local_ptr: usize, n: usize) -> PyResult<f64> {
    let estimator = Entropy::new_zhang(read_data(data_ptr, n)?);
    write_locals(&estimator, local_ptr, n)?;
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_bonachela(data_ptr: usize, n: usize) -> PyResult<f64> {
    Ok(Entropy::new_bonachela(read_data(data_ptr, n)?).global_value())
}

#[pyfunction]
fn discrete_entropy_chao_shen(data_ptr: usize, n: usize) -> PyResult<f64> {
    Ok(Entropy::new_chao_shen(read_data(data_ptr, n)?).global_value())
}

#[pyfunction]
fn discrete_entropy_chao_wang_jost(data_ptr: usize, n: usize) -> PyResult<f64> {
    Ok(Entropy::new_chao_wang_jost(read_data(data_ptr, n)?).global_value())
}

#[pyfunction]
fn discrete_entropy_bayes(
    data_ptr: usize,
    n: usize,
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
    Ok(Entropy::new_bayes(read_data(data_ptr, n)?, alpha, k_override).global_value())
}

#[pyfunction]
fn discrete_entropy_ansb(
    data_ptr: usize,
    n: usize,
    k_override: Option<usize>,
    undersampled_threshold: f64,
) -> PyResult<f64> {
    Ok(Entropy::new_ansb_with_threshold(
        read_data(data_ptr, n)?,
        k_override,
        undersampled_threshold,
    )
    .global_value())
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_entropy_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_mle_local, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_miller_madow, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_shrink, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_grassberger, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_zhang, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_ansb, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_bonachela, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_chao_shen, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_chao_wang_jost, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_bayes, module)?)?;
    Ok(())
}
