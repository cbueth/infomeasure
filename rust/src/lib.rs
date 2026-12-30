// SPDX-FileCopyrightText: 2026 Carlson Büth <code@cbueth.de>
// SPDX-License-Identifier: AGPL-3.0-or-later

//! Thin, stateless binding for the `infomeasure` Python package.
//!
//! Python owns public validation, descriptor preparation, warnings and
//! logarithmic-unit conversion. The core owns estimator calculations. Native
//! entries receive typed array/group descriptors; NumPy is deliberately not a
//! Rust dependency.

use pyo3::prelude::*;

mod common;
mod continuous;
mod descriptor;
mod discrete_cross_entropy;
mod discrete_entropy;
mod discrete_jsd;
mod discrete_mi_cmi;
mod discrete_te_cte;
mod expfam_kl;
mod expfam_ksg;
mod expfam_renyi_tsallis;
mod expfam_renyi_tsallis_mi_cmi;
mod expfam_renyi_tsallis_te_cte;
mod kernel_entropy;
mod kernel_mi_cmi;
mod kernel_te_cte;
mod ordinal_entropy;
mod ordinal_jsd;
mod ordinal_symbols;
mod output;
mod raw_buffer;
mod stats;

const BINDING_API_VERSION: u32 = 2;
const CORE_VERSION: &str = "0.7.0";

#[pymodule]
fn _native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let mut capabilities = Vec::new();
    capabilities.extend_from_slice(discrete_entropy::CAPABILITIES);
    capabilities.extend_from_slice(discrete_jsd::CAPABILITIES);
    capabilities.extend_from_slice(discrete_cross_entropy::CAPABILITIES);
    capabilities.extend_from_slice(discrete_mi_cmi::CAPABILITIES);
    capabilities.extend_from_slice(discrete_te_cte::CAPABILITIES);
    capabilities.extend_from_slice(expfam_kl::CAPABILITIES);
    capabilities.extend_from_slice(expfam_ksg::CAPABILITIES);
    capabilities.extend_from_slice(expfam_renyi_tsallis::CAPABILITIES);
    capabilities.extend_from_slice(expfam_renyi_tsallis_mi_cmi::CAPABILITIES);
    capabilities.extend_from_slice(expfam_renyi_tsallis_te_cte::CAPABILITIES);
    capabilities.extend_from_slice(kernel_entropy::CAPABILITIES);
    capabilities.extend_from_slice(kernel_mi_cmi::CAPABILITIES);
    capabilities.extend_from_slice(kernel_te_cte::CAPABILITIES);
    capabilities.extend_from_slice(ordinal_entropy::CAPABILITIES);
    capabilities.extend_from_slice(ordinal_jsd::CAPABILITIES);

    module.add("BINDING_API_VERSION", BINDING_API_VERSION)?;
    module.add("CORE_VERSION", CORE_VERSION)?;
    module.add("CAPABILITIES", capabilities)?;
    discrete_entropy::register(module)?;
    discrete_jsd::register(module)?;
    discrete_cross_entropy::register(module)?;
    discrete_mi_cmi::register(module)?;
    discrete_te_cte::register(module)?;
    expfam_kl::register(module)?;
    expfam_ksg::register(module)?;
    expfam_renyi_tsallis::register(module)?;
    expfam_renyi_tsallis_mi_cmi::register(module)?;
    expfam_renyi_tsallis_te_cte::register(module)?;
    kernel_entropy::register(module)?;
    kernel_mi_cmi::register(module)?;
    kernel_te_cte::register(module)?;
    ordinal_entropy::register(module)?;
    ordinal_jsd::register(module)?;
    stats::register(module)?;
    Ok(())
}
