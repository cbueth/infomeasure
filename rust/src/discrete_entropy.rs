// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

use infomeasure::estimators::approaches::discrete::discrete_utils::count_frequencies_slice;
use infomeasure::estimators::entropy::Entropy;
use infomeasure::estimators::traits::GlobalValue;
use ndarray::Array1;
use pyo3::prelude::*;

use crate::common::{
    counts_from_frequencies, normalize_variable_group_py, parse_alpha, write_scaled_locals,
};
use crate::stats::space_stats_from_counts;

pub(crate) const CAPABILITIES: &[&str] = &[
    "entropy.discrete.mle.global",
    "entropy.discrete.mle.local",
    "entropy.discrete.miller_madow.global",
    "entropy.discrete.miller_madow.local",
    "entropy.discrete.shrink.global",
    "entropy.discrete.shrink.local",
    "entropy.discrete.grassberger.global",
    "entropy.discrete.grassberger.local",
    "entropy.discrete.zhang.global",
    "entropy.discrete.zhang.local",
    "entropy.discrete.bonachela.global",
    "entropy.discrete.chao_shen.global",
    "entropy.discrete.chao_wang_jost.global",
    "entropy.discrete.bayes.global",
    "entropy.discrete.ansb.global",
];

macro_rules! discrete_global {
    ($name:ident, $borrowed:ident, $borrowed_alphabet:ident) => {
        #[pyfunction]
        fn $name(data: &Bound<'_, PyAny>) -> PyResult<f64> {
            let normalized = normalize_variable_group_py(data)?;
            let codes = normalized.as_slice();
            let estimator = match normalized.alphabet {
                Some(alphabet) => Entropy::$borrowed_alphabet(codes, alphabet),
                None => Entropy::$borrowed(codes),
            };
            Ok(estimator.global_value())
        }
    };
}

macro_rules! discrete_local {
    ($name:ident, $builder:ident) => {
        #[pyfunction]
        fn $name(data: &Bound<'_, PyAny>, local_ptr: usize, scale: f64) -> PyResult<f64> {
            let normalized = normalize_variable_group_py(data)?;
            let rows = normalized.rows;
            let codes = normalized.codes.into_owned();
            let estimator = Entropy::$builder(Array1::from_vec(codes));
            let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
            Ok(global)
        }
    };
}

// --- Maximum-likelihood -----------------------------------------------------

#[pyfunction]
fn discrete_entropy_mle_global(data: &Bound<'_, PyAny>) -> PyResult<f64> {
    let normalized = normalize_variable_group_py(data)?;
    let codes = normalized.as_slice();
    let estimator = match normalized.alphabet {
        Some(alphabet) => Entropy::new_discrete_from_slice_with_alphabet(codes, alphabet),
        None => Entropy::new_discrete_from_slice(codes),
    };
    Ok(estimator.global_value())
}

#[pyfunction]
fn discrete_entropy_mle_local(
    data: &Bound<'_, PyAny>,
    local_ptr: usize,
    scale: f64,
) -> PyResult<f64> {
    let normalized = normalize_variable_group_py(data)?;
    let rows = normalized.rows;
    let codes = normalized.codes.into_owned();
    let estimator = Entropy::new_discrete(Array1::from_vec(codes));
    let (_, global) = write_scaled_locals(&estimator, local_ptr, rows, scale, Some(rows))?;
    Ok(global)
}

// --- Bias-corrected / Bayesian / coverage estimators ------------------------

discrete_global!(
    discrete_entropy_miller_madow_global,
    new_miller_madow_from_slice,
    new_miller_madow_from_slice_with_alphabet
);
discrete_local!(discrete_entropy_miller_madow_local, new_miller_madow);

discrete_global!(
    discrete_entropy_shrink_global,
    new_shrink_from_slice,
    new_shrink_from_slice_with_alphabet
);
discrete_local!(discrete_entropy_shrink_local, new_shrink);

discrete_global!(
    discrete_entropy_grassberger_global,
    new_grassberger_from_slice,
    new_grassberger_from_slice_with_alphabet
);
discrete_local!(discrete_entropy_grassberger_local, new_grassberger);

discrete_global!(
    discrete_entropy_zhang_global,
    new_zhang_from_slice,
    new_zhang_from_slice_with_alphabet
);
discrete_local!(discrete_entropy_zhang_local, new_zhang);

discrete_global!(
    discrete_entropy_bonachela_global,
    new_bonachela_from_slice,
    new_bonachela_from_slice_with_alphabet
);

discrete_global!(
    discrete_entropy_chao_shen_global,
    new_chao_shen_from_slice,
    new_chao_shen_from_slice_with_alphabet
);

/// Calculate global Chao-Wang-Jost entropy and report compact space statistics
/// `(global_nats, (n, k, f1, f2))` for Python-owned warnings.
#[pyfunction]
fn discrete_entropy_chao_wang_jost_global(
    data: &Bound<'_, PyAny>,
) -> PyResult<(f64, (usize, usize, usize, usize))> {
    let normalized = normalize_variable_group_py(data)?;
    let codes = normalized.as_slice();
    let frequencies = count_frequencies_slice(codes);
    let stats = space_stats_from_counts(&frequencies);
    let support = counts_from_frequencies(frequencies, "Chao-Wang-Jost")?;
    let estimator = Entropy::new_chao_wang_jost_from_counts(&support);
    Ok((estimator.global_value(), stats.tuple()))
}

/// Calculate global Bayesian entropy with the requested Dirichlet prior and
/// optional support-size override.
#[pyfunction]
fn discrete_entropy_bayes_global(
    data: &Bound<'_, PyAny>,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let alpha = parse_alpha(alpha_kind, alpha_value)?;
    let normalized = normalize_variable_group_py(data)?;
    let codes = normalized.as_slice();
    let estimator = match normalized.alphabet {
        Some(alphabet) => {
            Entropy::new_bayes_from_slice_with_alphabet(codes, alphabet, alpha, k_override)
        }
        None => Entropy::new_bayes_from_slice(codes, alpha, k_override),
    };
    Ok(estimator.global_value())
}

/// Calculate global ANSB entropy and report compact space statistics
/// `(global_nats, (n, k, f1, f2))` for Python-owned warnings.
///
/// The Python adapter owns warning emission and the undefined/no-coincidence
/// decision. Returning NaN without invoking the core for non-positive
/// coincidences keeps the core's process-wide stderr warnings suppressed.
#[pyfunction]
fn discrete_entropy_ansb_global(
    data: &Bound<'_, PyAny>,
    k_override: Option<usize>,
) -> PyResult<(f64, (usize, usize, usize, usize))> {
    let normalized = normalize_variable_group_py(data)?;
    let codes = normalized.as_slice();
    let frequencies = count_frequencies_slice(codes);
    let stats = space_stats_from_counts(&frequencies);
    let n = stats.n;
    let k_effective = k_override.unwrap_or(stats.k);
    if n <= k_effective {
        return Ok((f64::NAN, stats.tuple()));
    }
    let support = counts_from_frequencies(frequencies, "ANSB")?;
    let estimator =
        Entropy::new_ansb_from_counts_with_threshold(&support, k_override, f64::INFINITY);
    Ok((estimator.global_value(), stats.tuple()))
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_entropy_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_mle_local, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete_entropy_miller_madow_global,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        discrete_entropy_miller_madow_local,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_shrink_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_shrink_local, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete_entropy_grassberger_global,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(
        discrete_entropy_grassberger_local,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_zhang_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_zhang_local, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_bonachela_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_chao_shen_global, module)?)?;
    module.add_function(wrap_pyfunction!(
        discrete_entropy_chao_wang_jost_global,
        module
    )?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_bayes_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_entropy_ansb_global, module)?)?;
    Ok(())
}
