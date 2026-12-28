// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Native discrete Jensen-Shannon divergence operations.
//!
//! Python supplies one typed descriptor group per distribution. All groups are
//! normalized through one shared label table, then each distribution builds its
//! own support counts so Bayes K/alpha resolution and shrinkage intensity use
//! the distribution's observed support rather than the union alphabet.

use infomeasure::estimators::approaches::discrete::DiscreteCounts;
use infomeasure::estimators::approaches::discrete::discrete_utils::count_frequencies_slice;
use infomeasure::estimators::composite_measures::{JsdError, jsd};
use infomeasure::estimators::entropy::Entropy;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::common::{counts_from_frequencies, normalize_shared_variable_groups_py, parse_alpha};

pub(crate) const CAPABILITIES: &[&str] = &[
    "jsd.discrete.mle.global",
    "jsd.discrete.bayes.global",
    "jsd.discrete.shrink.global",
];

fn normalized_supports(groups: &Bound<'_, PyAny>) -> PyResult<Vec<DiscreteCounts>> {
    let normalized = normalize_shared_variable_groups_py(groups)?;
    let mut supports = Vec::with_capacity(normalized.len());
    for item in &normalized {
        let frequencies = count_frequencies_slice(item.as_slice());
        supports.push(counts_from_frequencies(frequencies, "JSD")?);
    }
    Ok(supports)
}

fn jsd_error_message(error: &JsdError) -> String {
    error.to_string()
}

fn jsd_error(error: JsdError) -> PyErr {
    PyValueError::new_err(jsd_error_message(&error))
}

fn mle_from_supports(supports: &[DiscreteCounts]) -> Result<f64, JsdError> {
    let dists: Vec<_> = supports
        .iter()
        .map(Entropy::new_discrete_from_counts)
        .collect();
    jsd(&dists, None)
}

fn shrink_from_supports(supports: &[DiscreteCounts]) -> Result<f64, JsdError> {
    let dists: Vec<_> = supports
        .iter()
        .map(Entropy::new_shrink_from_counts)
        .collect();
    jsd(&dists, None)
}

fn bayes_from_supports(
    supports: &[DiscreteCounts],
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<Result<f64, JsdError>> {
    let alpha = parse_alpha(alpha_kind, alpha_value)?;
    let dists: Vec<_> = supports
        .iter()
        .map(|support| Entropy::new_bayes_from_counts(support, alpha.clone(), k_override))
        .collect();
    Ok(jsd(&dists, None))
}

/// Global discrete maximum-likelihood JSD from one descriptor group per
/// distribution, in nats.
#[pyfunction]
fn discrete_jsd_mle_global(groups: &Bound<'_, PyAny>) -> PyResult<f64> {
    let supports = normalized_supports(groups)?;
    mle_from_supports(&supports).map_err(jsd_error)
}

/// Global discrete Bayesian JSD from one descriptor group per distribution,
/// in nats.
#[pyfunction]
fn discrete_jsd_bayes_global(
    groups: &Bound<'_, PyAny>,
    alpha_kind: &str,
    alpha_value: f64,
    k_override: Option<usize>,
) -> PyResult<f64> {
    let supports = normalized_supports(groups)?;
    bayes_from_supports(&supports, alpha_kind, alpha_value, k_override)?.map_err(jsd_error)
}

/// Global discrete shrinkage JSD from one descriptor group per distribution,
/// in nats.
#[pyfunction]
fn discrete_jsd_shrink_global(groups: &Bound<'_, PyAny>) -> PyResult<f64> {
    let supports = normalized_supports(groups)?;
    shrink_from_supports(&supports).map_err(jsd_error)
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(discrete_jsd_mle_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_jsd_bayes_global, module)?)?;
    module.add_function(wrap_pyfunction!(discrete_jsd_shrink_global, module)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use infomeasure::estimators::approaches::discrete::bayes::AlphaParam;
    use ndarray::array;

    #[test]
    fn mle_uses_each_distribution_observed_support() {
        let supports = [
            DiscreteCounts::try_new(&[0, 1], &[2, 1]).expect("valid support"),
            DiscreteCounts::try_new(&[0], &[3]).expect("valid support"),
        ];
        let expected = jsd(
            &[
                Entropy::new_discrete(array![0, 0, 1]),
                Entropy::new_discrete(array![0, 0, 0]),
            ],
            None,
        )
        .expect("valid JSD");
        assert!((mle_from_supports(&supports).expect("valid JSD") - expected).abs() < 1e-12);
    }

    #[test]
    fn bayes_resolves_adaptive_alpha_per_distribution_support() {
        let supports = [
            DiscreteCounts::try_new(&[0, 1], &[2, 1]).expect("valid support"),
            DiscreteCounts::try_new(&[0], &[3]).expect("valid support"),
        ];
        let expected = jsd(
            &[
                Entropy::new_bayes(array![0, 0, 1], AlphaParam::SchGrass, None),
                Entropy::new_bayes(array![0, 0, 0], AlphaParam::SchGrass, None),
            ],
            None,
        )
        .expect("valid JSD");
        let actual = bayes_from_supports(&supports, "sch-grass", 0.0, None)
            .expect("valid alpha")
            .expect("valid JSD");
        assert!((actual - expected).abs() < 1e-12);
    }

    #[test]
    fn shrink_uses_each_distribution_observed_support() {
        let supports = [
            DiscreteCounts::try_new(&[0, 1, 2], &[3, 2, 1]).expect("valid support"),
            DiscreteCounts::try_new(&[0, 1], &[2, 2]).expect("valid support"),
        ];
        let expected = jsd(
            &[
                Entropy::new_shrink(array![0, 0, 0, 1, 1, 2]),
                Entropy::new_shrink(array![0, 0, 1, 1]),
            ],
            None,
        )
        .expect("valid JSD");
        assert!((shrink_from_supports(&supports).expect("valid JSD") - expected).abs() < 1e-12);
    }

    #[test]
    fn empty_supports_map_to_empty_input_error_message() {
        let error = mle_from_supports(&[]).expect_err("empty JSD must fail");
        assert!(jsd_error_message(&error).contains("at least one input distribution"));
    }
}
